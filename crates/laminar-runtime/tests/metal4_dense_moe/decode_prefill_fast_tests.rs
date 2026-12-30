//! Live Apple Silicon Metal 3.1+ & Metal 4 (`mpp::tensor_ops::matmul2d`) FP64 oracle parity
//! tests for the zero-LUT ALU FP8-B128 / NVFP4 decode (`M=1..8`) and high-throughput double- /
//! single-buffered prefill (`M>=64`) fast paths.

use laminar_core::dsl::{
    LaminarNvfp4Gemm4rParams, LaminarNvfp4GemmM4Params, Metal4FastPathFlags,
    lower_metal::emit_canonical_metal4_fast_paths_source,
};
use laminar_runtime::{KernelCache, MetalLibrary, MetalPipelineOptions, MetalRuntime};

use super::common::{
    GemmDims, Rng, as_bytes, assert_bf16_close, bf16_bits_to_f64, f32_to_bf16_bits, read_bf16_f64,
    upload_slice,
};

#[inline]
fn e4m3_to_f32(raw: u8) -> f32 {
    if (raw & 0x7F) == 0x7F {
        return 0.0;
    }
    let sign = if (raw & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = i32::from((raw >> 3) & 0x0F);
    let mant = i32::from(raw & 0x07);
    let val = if exp == 0 {
        (mant as f32) * 2.0f32.powi(-9)
    } else {
        (1.0f32 + (mant as f32) / 8.0f32) * 2.0f32.powi(exp - 7)
    };
    sign * val
}

const E2M1_TABLE: [f64; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn compile_lib(rt: &MetalRuntime, flags: Metal4FastPathFlags) -> MetalLibrary {
    let msl = emit_canonical_metal4_fast_paths_source(flags);
    rt.compile_library(&msl)
        .expect("compile Metal library for decode/prefill fast paths")
}

struct Fp8Case {
    x_bf16: Vec<u16>,
    w_u8: Vec<u8>,
    s_f32: Vec<f32>,
    expected: Vec<f64>,
}

fn build_fp8_case(m: usize, n: usize, k: usize, seed: u64) -> Fp8Case {
    let mut rng = Rng::new(seed);
    let nb = n.div_ceil(128);
    let kb = k.div_ceil(128);
    let x_bf16: Vec<u16> = (0..m * k)
        .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
        .collect();
    let w_u8: Vec<u8> = (0..n * k)
        .map(|_| {
            let b = (rng.next_u32() & 0xFF) as u8;
            (b & 0x80) | ((b & 0x7F) % 0x58)
        })
        .collect();
    let s_f32: Vec<f32> = (0..nb * kb).map(|_| rng.next_f32(0.01, 0.08)).collect();

    let mut expected = vec![0.0f64; m * n];
    for mi in 0..m {
        let xr = &x_bf16[mi * k..(mi + 1) * k];
        for ni in 0..n {
            let wr = &w_u8[ni * k..(ni + 1) * k];
            let s_row = (ni / 128) * kb;
            let mut sum = 0.0f64;
            for ki in 0..k {
                let sc = f64::from(s_f32[s_row + (ki / 128)]);
                let wv = f64::from(e4m3_to_f32(wr[ki])) * sc;
                sum += bf16_bits_to_f64(xr[ki]) * wv;
            }
            expected[mi * n + ni] = sum;
        }
    }
    Fp8Case {
        x_bf16,
        w_u8,
        s_f32,
        expected,
    }
}

struct Nvfp4Case {
    gs2: f32,
    x_bf16: Vec<u16>,
    w_u8: Vec<u8>,
    sc_u8: Vec<u8>,
    y_init_bf16: Vec<u16>,
    expected_overwrite: Vec<f64>,
    expected_add: Vec<f64>,
}

fn build_nvfp4_case(m: usize, n: usize, k: usize, seed: u64) -> Nvfp4Case {
    assert!(k.is_multiple_of(16));
    let mut rng = Rng::new(seed);
    let x_bf16: Vec<u16> = (0..m * k)
        .map(|_| f32_to_bf16_bits(rng.next_f32(-0.4, 0.4)))
        .collect();
    let w_u8: Vec<u8> = (0..n * (k / 2))
        .map(|_| (rng.next_u32() & 0xFF) as u8)
        .collect();
    let sc_u8: Vec<u8> = (0..n * (k / 16))
        .map(|_| 0x20 + ((rng.next_u32() % 0x30) as u8))
        .collect();
    let y_init_bf16: Vec<u16> = (0..m * n)
        .map(|_| f32_to_bf16_bits(rng.next_f32(-0.3, 0.3)))
        .collect();
    let gs2 = 0.03125f32;

    let mut expected_overwrite = vec![0.0f64; m * n];
    let mut expected_add = vec![0.0f64; m * n];
    let k_half = k / 2;
    let k_blk = k / 16;
    for mi in 0..m {
        let xr = &x_bf16[mi * k..(mi + 1) * k];
        for ni in 0..n {
            let wr = &w_u8[ni * k_half..(ni + 1) * k_half];
            let sr = &sc_u8[ni * k_blk..(ni + 1) * k_blk];
            let mut sum = 0.0f64;
            for blk in 0..k_blk {
                let sc = f64::from(e4m3_to_f32(sr[blk]));
                for j in 0..8 {
                    let byte = wr[blk * 8 + j];
                    let k0 = blk * 16 + j * 2;
                    sum += bf16_bits_to_f64(xr[k0]) * E2M1_TABLE[usize::from(byte & 0x0F)] * sc;
                    sum += bf16_bits_to_f64(xr[k0 + 1]) * E2M1_TABLE[usize::from(byte >> 4)] * sc;
                }
            }
            let val = sum * f64::from(gs2);
            expected_overwrite[mi * n + ni] = val;
            expected_add[mi * n + ni] = bf16_bits_to_f64(y_init_bf16[mi * n + ni]) + val;
        }
    }
    Nvfp4Case {
        gs2,
        x_bf16,
        w_u8,
        sc_u8,
        y_init_bf16,
        expected_overwrite,
        expected_add,
    }
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    reason = "Exercises all 27 new FP8-B128 ALU decode, Split-K, and Metal 4 prefill entrypoints against an FP64 oracle."
)]
fn fp8_b128_alu_decode_and_m4_prefill_fp64_parity() {
    let cache = KernelCache::default_dir().expect("cache");
    let Ok(rt) = MetalRuntime::new(&cache) else {
        return;
    };
    let flags = Metal4FastPathFlags {
        dense_moe_fast: true,
        ..Metal4FastPathFlags::default()
    };
    let lib = compile_lib(&rt, flags);
    let has_m4 = rt.supports_metal4_mpp();

    // 1. M=1..8 ALU decode kernels (unaligned N=133, K=272 % 16 == 0)
    let n = 133usize;
    let k = 272usize;
    for nt in 1usize..=8usize {
        let case = build_fp8_case(nt, n, k, 1000 + nt as u64);
        let x_buf = upload_slice(&rt, &case.x_bf16);
        let w_buf = upload_slice(&rt, &case.w_u8);
        let s_buf = upload_slice(&rt, &case.s_f32);
        let y_buf = rt.alloc_buffer(nt * n * 2).expect("y_buf");
        let p = GemmDims {
            m: nt as u32,
            n: n as u32,
            k: k as u32,
        };

        let mut entries: Vec<(String, [u32; 3], u32)> = Vec::new();
        if nt == 1 {
            entries.push((
                "laminar_gemm_fp8_b128_alu_32l2r_256_t1".to_string(),
                [(n as u32).div_ceil(16), 1, 1],
                256,
            ));
            entries.push((
                "laminar_gemm_fp8_b128_alu_32l1r_32_t1".to_string(),
                [n as u32, 1, 1],
                32,
            ));
        } else {
            entries.push((
                format!("laminar_gemm_fp8_b128_alu_16l1r_t{nt}"),
                [(n as u32).div_ceil(8), 1, 1],
                128,
            ));
            if nt >= 4 {
                entries.push((
                    format!("laminar_gemm_fp8_b128_alu_8l1r_t{nt}"),
                    [(n as u32).div_ceil(16), 1, 1],
                    128,
                ));
            }
            if nt <= 6 {
                entries.push((
                    format!("laminar_gemm_fp8_b128_alu_coop64_t{nt}"),
                    [n as u32, 1, 1],
                    64,
                ));
            }
        }

        for (entry, grid, tg) in entries {
            let opts = MetalPipelineOptions {
                tg_size_multiple_of_simd: true,
                max_total_threads_per_tg: tg,
                immutable_buffer_mask: 0b0111,
                function_constants: &[],
            };
            let pipe = rt
                .library_pipeline_with_options(&lib, &entry, &opts)
                .expect(&entry);
            rt.dispatch_device_buffers(
                &pipe,
                &[&x_buf, &w_buf, &s_buf, &y_buf],
                as_bytes(&p),
                grid,
                [tg, 1, 1],
                1,
            )
            .expect(&entry);
            let got = read_bf16_f64(&y_buf, nt * n);
            assert_bf16_close(&entry, &got, &case.expected, 2.5e-2, 2.5e-2);
        }
    }

    if !has_m4 {
        return;
    }

    // 2. Metal 4 FP8-B128 Split-K (full tiles and every 16-element K remainder)
    let sk_configs: &[(&str, u32)] = &[
        ("laminar_gemm_fp8_b128_m4_sk8_8x16x32", 256),
        ("laminar_gemm_fp8_b128_m4_sk12_8x16x32", 384),
        ("laminar_gemm_fp8_b128_m4_sk8_ld64_8x16x64", 256),
        ("laminar_gemm_fp8_b128_m4_sk12_8x16x64", 384),
    ];
    for &(m, nn, kk, seed) in &[
        (6usize, 133usize, 528usize, 1101u64),
        (8, 53, 144, 1102),
        (1, 17, 16, 1103),
        (7, 35, 96, 1104),
        (11, 49, 112, 1105),
        (8, 32, 128, 1106),
    ] {
        let mut case = build_fp8_case(m, nn, kk, seed);
        // Poison the padding after the last row. Reading past a partial K
        // tile propagates a NaN even when the matching weights are zero.
        case.x_bf16.extend([0x7fc0; 64]);
        let x_buf = upload_slice(&rt, &case.x_bf16);
        let w_buf = upload_slice(&rt, &case.w_u8);
        let s_buf = upload_slice(&rt, &case.s_f32);
        let y_buf = rt.alloc_buffer(m * nn * 2).expect("y_buf");
        let p = GemmDims {
            m: m as u32,
            n: nn as u32,
            k: kk as u32,
        };
        for &(entry, tg) in sk_configs {
            let opts = MetalPipelineOptions {
                tg_size_multiple_of_simd: true,
                max_total_threads_per_tg: tg,
                immutable_buffer_mask: 0b0111,
                function_constants: &[],
            };
            let pipe = rt
                .library_pipeline_with_options(&lib, entry, &opts)
                .expect(entry);
            rt.dispatch_device_buffers(
                &pipe,
                &[&x_buf, &w_buf, &s_buf, &y_buf],
                as_bytes(&p),
                [(nn as u32).div_ceil(16), (m as u32).div_ceil(8), 1],
                [tg, 1, 1],
                1,
            )
            .expect(entry);
            let got = read_bf16_f64(&y_buf, m * nn);
            assert_bf16_close(
                &format!("{entry} m={m} n={nn} k={kk}"),
                &got,
                &case.expected,
                2.5e-2,
                2.5e-2,
            );
        }
    }

    // 3. Metal 4 FP8-B128 High-Throughput Prefill DB (both interior-aligned & odd-tail shapes)
    let prefill_configs: &[(&str, u32)] = &[
        ("laminar_gemm_fp8_b128_m4_64x32x64_db", 64),
        ("laminar_gemm_fp8_b128_m4_128x32x64_db", 128),
        ("laminar_gemm_fp8_b128_m4_256x32x128_db", 256),
        ("laminar_gemm_fp8_b128_m4_256x32x256_db", 256),
    ];
    for &(m, nn, kk, seed) in &[(256usize, 96usize, 512usize, 1201u64), (71, 77, 300, 1202)] {
        let case = build_fp8_case(m, nn, kk, seed);
        let x_buf = upload_slice(&rt, &case.x_bf16);
        let w_buf = upload_slice(&rt, &case.w_u8);
        let s_buf = upload_slice(&rt, &case.s_f32);
        let y_buf = rt.alloc_buffer(m * nn * 2).expect("y_buf");
        let p = GemmDims {
            m: m as u32,
            n: nn as u32,
            k: kk as u32,
        };
        let opts128 = MetalPipelineOptions {
            tg_size_multiple_of_simd: true,
            max_total_threads_per_tg: 128,
            immutable_buffer_mask: 0b0111,
            function_constants: &[],
        };
        for &(entry, bm) in prefill_configs {
            let pipe = rt
                .library_pipeline_with_options(&lib, entry, &opts128)
                .expect(entry);
            rt.dispatch_device_buffers(
                &pipe,
                &[&x_buf, &w_buf, &s_buf, &y_buf],
                as_bytes(&p),
                [(nn as u32).div_ceil(32), (m as u32).div_ceil(bm), 1],
                [128, 1, 1],
                1,
            )
            .expect(entry);
            let got = read_bf16_f64(&y_buf, m * nn);
            assert_bf16_close(
                &format!("{entry} m={m} n={nn} k={kk}"),
                &got,
                &case.expected,
                2.5e-2,
                2.5e-2,
            );
        }
    }
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    reason = "Exercises all 13 new NVFP4 ALU decode, Split-K, and Metal 4 prefill entrypoints against an FP64 oracle."
)]
fn nvfp4_alu_decode_and_m4_prefill_fp64_parity() {
    let cache = KernelCache::default_dir().expect("cache");
    let Ok(rt) = MetalRuntime::new(&cache) else {
        return;
    };
    let flags = Metal4FastPathFlags {
        nvfp4_fast: true,
        ..Metal4FastPathFlags::default()
    };
    let lib = compile_lib(&rt, flags);
    let has_m4 = rt.supports_metal4_mpp();

    // 1. M=1..6 ALU decode kernels (unaligned N=133, K=272, both add_inplace=0/1)
    let n = 133usize;
    let k = 272usize;
    for nt in 1usize..=6usize {
        let case = build_nvfp4_case(nt, n, k, 2000 + nt as u64);
        let x_buf = upload_slice(&rt, &case.x_bf16);
        let w_buf = upload_slice(&rt, &case.w_u8);
        let s_buf = upload_slice(&rt, &case.sc_u8);

        let (entry, grid, tg) = if nt == 1 {
            (
                "laminar_nvfp4_gemm_alu_32l1r_32_t1".to_string(),
                [n as u32, 1, 1],
                32u32,
            )
        } else {
            (
                format!("laminar_nvfp4_gemm_alu_coop64_2r_t{nt}"),
                [(n as u32).div_ceil(2), 1, 1],
                64u32,
            )
        };
        let opts = MetalPipelineOptions {
            tg_size_multiple_of_simd: true,
            max_total_threads_per_tg: tg,
            immutable_buffer_mask: 0b0111,
            function_constants: &[],
        };
        let pipe = rt
            .library_pipeline_with_options(&lib, &entry, &opts)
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
                grid,
                [tg, 1, 1],
                1,
            )
            .expect(&entry);
            let got = read_bf16_f64(&y_buf, nt * n);
            let expected = if add_inplace != 0 {
                &case.expected_add
            } else {
                &case.expected_overwrite
            };
            assert_bf16_close(
                &format!("{entry} add={add_inplace}"),
                &got,
                expected,
                1.5e-2,
                2.0e-2,
            );
        }
    }

    if !has_m4 {
        return;
    }

    // 2. Metal 4 NVFP4 ALU Split-K (sk4/sk7/sk14, add_inplace=0/1)
    let sk_configs: &[(&str, u32)] = &[
        ("laminar_nvfp4_gemm_m4_alu_sk4_8x16x64", 128),
        ("laminar_nvfp4_gemm_m4_alu_sk7_8x16x64", 224),
        ("laminar_nvfp4_gemm_m4_alu_sk14_8x16x64", 448),
    ];
    for &(m, nn, kk, seed) in &[
        (6usize, 133usize, 528usize, 2101u64),
        (8, 53, 144, 2102),
        (1, 17, 16, 2103),
        (7, 35, 96, 2104),
        (11, 49, 112, 2105),
        (8, 32, 128, 2106),
    ] {
        let mut case = build_nvfp4_case(m, nn, kk, seed);
        // The partial activation tile must not consume a following NaN.
        case.x_bf16.extend([0x7fc0; 64]);
        let x_buf = upload_slice(&rt, &case.x_bf16);
        let w_buf = upload_slice(&rt, &case.w_u8);
        let s_buf = upload_slice(&rt, &case.sc_u8);
        for &(entry, tg) in sk_configs {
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
                    n: nn as u32,
                    k: kk as u32,
                    gs2: case.gs2,
                    add_inplace,
                };
                rt.dispatch_device_buffers(
                    &pipe,
                    &[&x_buf, &w_buf, &s_buf, &y_buf],
                    as_bytes(&p),
                    [(nn as u32).div_ceil(16), (m as u32).div_ceil(8), 1],
                    [tg, 1, 1],
                    1,
                )
                .expect(entry);
                let got = read_bf16_f64(&y_buf, m * nn);
                let expected = if add_inplace != 0 {
                    &case.expected_add
                } else {
                    &case.expected_overwrite
                };
                assert_bf16_close(
                    &format!("{entry} m={m} n={nn} k={kk} add={add_inplace}"),
                    &got,
                    expected,
                    1.5e-2,
                    2.0e-2,
                );
            }
        }
    }

    // 3. Metal 4 NVFP4 High-Throughput Prefill (64x32x128_db, 128x32x128_db, 256x32x256_sb/db)
    let prefill_configs: &[(&str, u32)] = &[
        ("laminar_nvfp4_gemm_m4_64x32x128_db", 64),
        ("laminar_nvfp4_gemm_m4_128x32x128_db", 128),
        ("laminar_nvfp4_gemm_m4_256x32x256_sb", 256),
        ("laminar_nvfp4_gemm_m4_256x32x256_db", 256),
    ];
    for &(m, nn, kk, seed) in &[(256usize, 96usize, 512usize, 2201u64), (71, 77, 320, 2202)] {
        let case = build_nvfp4_case(m, nn, kk, seed);
        let x_buf = upload_slice(&rt, &case.x_bf16);
        let w_buf = upload_slice(&rt, &case.w_u8);
        let s_buf = upload_slice(&rt, &case.sc_u8);
        let opts128 = MetalPipelineOptions {
            tg_size_multiple_of_simd: true,
            max_total_threads_per_tg: 128,
            immutable_buffer_mask: 0b0111,
            function_constants: &[],
        };
        for &(entry, bm) in prefill_configs {
            let pipe = rt
                .library_pipeline_with_options(&lib, entry, &opts128)
                .expect(entry);
            for add_inplace in [0u32, 1u32] {
                let y_buf = upload_slice(&rt, &case.y_init_bf16);
                let p = LaminarNvfp4GemmM4Params {
                    m: m as u32,
                    n: nn as u32,
                    k: kk as u32,
                    gs2: case.gs2,
                    add_inplace,
                };
                rt.dispatch_device_buffers(
                    &pipe,
                    &[&x_buf, &w_buf, &s_buf, &y_buf],
                    as_bytes(&p),
                    [(nn as u32).div_ceil(32), (m as u32).div_ceil(bm), 1],
                    [128, 1, 1],
                    1,
                )
                .expect(entry);
                let got = read_bf16_f64(&y_buf, m * nn);
                let expected = if add_inplace != 0 {
                    &case.expected_add
                } else {
                    &case.expected_overwrite
                };
                assert_bf16_close(
                    &format!("{entry} m={m} n={nn} k={kk} add={add_inplace}"),
                    &got,
                    expected,
                    1.5e-2,
                    2.0e-2,
                );
            }
        }
    }
}
