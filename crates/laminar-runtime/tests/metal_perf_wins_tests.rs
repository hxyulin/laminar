//! Live Apple Silicon Metal 4 empirical verification & benchmark suite for:
//! - Win #1: `MTLComputePipelineDescriptor` hints (`tg_mult_simd`, `max_tg`, `MTLMutabilityImmutable`)
//! - Win #5: Metal `[[function_constant]]` specialization (`FC_K_DIM`, `FC_ADD_INPLACE`)
//! - Win #6: Split-K NVFP4 decode (`SPLIT_K = 2, 4, 8`) for skinny projections (`N=512, K=6656/16384`)
//! - Win #7: `BlockIr` `TileMmaDirectDst` (direct `c_coop -> device`, zero `threadgroup` round-trip)
//! - Win #8: Live M5 Max NVFP4 tile autotuner sweep (`M = 1..256`, including new `m4_16x32x64`!)

#![cfg(target_os = "macos")]

use std::collections::BTreeMap;
use std::fmt::Write as _;

const LINEAR_IMM: u32 = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4);

use laminar_core::dsl::memory_model::AccessScope;
use laminar_core::dsl::{
    ArgRole, BlockStmt, CanonicalBundleSpec, EvalPrecision, EvalScalar, KernelAbi, KernelAbiParam,
    KernelArgSpec, LaminarNvfp4Gemm4rParams, LaminarNvfp4GemmM4Params, LaunchGeometry, MemLayout,
    MmaSourceKind, MmaTailGuard, MmaTileOp, QuantEncoding, ScalarParam, ScalarType, SharedAlloc,
    TileMmaCompute, TileMmaDirectDst,
    block_dsl::{
        bid_x, bid_y, l_comptime_for, l_let_u32, l_store_global, lane_pred, let_u32, load_shared,
        mk_kernel, sync_cta, tid_x, u32_lit, var,
    },
    e4m3_to_f32_alu, emit_block_kernel_metal, emit_canonical_decoder_metal_source, eval_block_ir,
    f64_to_f16, run_block_passes, specialize_block_kernel,
};
use laminar_runtime::{
    KernelCache, MetalBuffer, MetalFnConstant, MetalLanguageVersion, MetalPipelineOptions,
    MetalRuntime,
};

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
struct SplitKParams {
    n: u32,
    k: u32,
    split_k: u32,
    gs2: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SplitKReduceParams {
    n: u32,
    split_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemvLegacyParams {
    gs2: f32,
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmLegacyParams {
    gs2: f32,
    m: u32,
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
#[expect(
    clippy::struct_field_names,
    reason = "Matches Metal ABI struct field names"
)]
struct BlockMmaBenchParams {
    m_dim: u32,
    n_dim: u32,
    k_dim: u32,
}

fn as_bytes<T: Copy>(val: &T) -> &[u8] {
    // SAFETY: `T` is a plain `#[repr(C)]` `Copy` POD struct.
    unsafe { std::slice::from_raw_parts(std::ptr::from_ref::<T>(val).cast::<u8>(), size_of::<T>()) }
}

fn upload_slice<T: Copy>(rt: &MetalRuntime, data: &[T]) -> MetalBuffer {
    let byte_len = std::mem::size_of_val(data);
    let mut buf = rt.alloc_buffer(byte_len.max(4)).expect("alloc_buffer");
    if byte_len > 0 {
        // SAFETY: `T` is plain `Copy` numeric data.
        let src = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), byte_len) };
        buf.as_bytes_mut()[..byte_len].copy_from_slice(src);
    }
    buf
}

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

#[inline]
fn bf16_bits_to_f64(b: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(b) << 16))
}

#[inline]
fn e2m1_nib_to_f64(nib: u8) -> f64 {
    const LUT: [f64; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[(nib & 0x0F) as usize]
}

fn read_bf16_as_f64(buf: &MetalBuffer, len: usize) -> Vec<f64> {
    let bytes = buf.as_bytes();
    (0..len)
        .map(|i| bf16_bits_to_f64(u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]])))
        .collect()
}

#[expect(
    clippy::many_single_char_names,
    reason = "Standard matrix dimensions (m, n, k, x, w) for NVFP4 test generator."
)]
fn make_nvfp4_data(m: usize, n: usize, k: usize) -> (Vec<u16>, Vec<u8>, Vec<u8>) {
    let mut x = vec![0u16; m * k];
    for (i, slot) in x.iter_mut().enumerate() {
        let v = (((i * 13 + 7) % 19) as f32 - 9.0) * 0.05;
        *slot = f32_to_bf16_bits(v);
    }
    let mut w = vec![0u8; n * (k / 2)];
    for (i, slot) in w.iter_mut().enumerate() {
        let lo = ((i * 5 + 3) % 16) as u8;
        let hi = ((i * 11 + 1) % 16) as u8;
        *slot = lo | (hi << 4);
    }
    let mut sc = vec![0u8; n * (k / 16)];
    for (i, s) in sc.iter_mut().enumerate() {
        // Valid positive FP8 E4M3 scales in ~[0.125, 1.0]
        const SCALES: [u8; 4] = [0x20, 0x28, 0x30, 0x38];
        *s = SCALES[i & 3];
    }
    (x, w, sc)
}

fn ref_nvfp4_row(x_row: &[u16], w_row: &[u8], s_row: &[u8], gs2: f64) -> f64 {
    let mut acc = 0.0f64;
    for (col, &xb) in x_row.iter().enumerate() {
        let byte = w_row[col >> 1];
        let nib = if (col & 1) == 0 {
            byte & 0x0F
        } else {
            byte >> 4
        };
        let sf = f64::from(e4m3_to_f32_alu(s_row[col >> 4] & 0x7F));
        acc += bf16_bits_to_f64(xb) * e2m1_nib_to_f64(nib) * sf * gs2;
    }
    acc
}

#[expect(
    clippy::too_many_arguments,
    reason = "Explicit Metal dispatch parameters (pso, buffers, params, grid, tg, warmup, iters)."
)]
fn bench_us(
    rt: &MetalRuntime,
    pso: &laminar_runtime::MetalPipeline,
    bufs: &[&MetalBuffer],
    params: &[u8],
    grid: [u32; 3],
    tg: [u32; 3],
    warmup: u32,
    iters: u32,
) -> f64 {
    let _ = rt
        .dispatch_device_buffers(pso, bufs, params, grid, tg, warmup)
        .expect("warmup");
    let mut samples = Vec::with_capacity(5);
    for _ in 0..5 {
        let secs = rt
            .dispatch_device_buffers(pso, bufs, params, grid, tg, iters)
            .expect("timed");
        samples.push((secs * 1e6) / f64::from(iters));
    }
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    reason = "Runs live M5 Max parity + A/B microbenchmarks for Wins #1, #5, #6, #8."
)]
fn test_live_metal_perf_wins_fc_splitk_and_autotune_sweep() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = KernelCache::new(dir.path().to_path_buf()).expect("KernelCache::new");
    if !MetalRuntime::is_available(&cache) {
        eprintln!("skipping Metal perf wins test (no Metal GPU)");
        return;
    }
    let rt = MetalRuntime::new(&cache).expect("MetalRuntime::new");
    let dev_name = rt.device_name();
    eprintln!(
        "\n=== Live Metal Optimization Suite on {dev_name} (Metal4={}) ===",
        rt.supports_metal4_mpp()
    );

    let mut spec = CanonicalBundleSpec::default();
    spec.weight_precisions
        .push(laminar_core::dsl::CanonicalWeightPrecision::Nvfp4W4A16);
    let msl = emit_canonical_decoder_metal_source(&spec).expect("emit canonical metal");
    let lib = rt
        .compile_library_with_version(&msl, MetalLanguageVersion::Auto)
        .expect("compile Metal 4 library");

    let gs2 = 0.25f32;

    // ------------------------------------------------------------------
    // 1. Parity + Benchmark: Win #5 (function_constant) & Win #1 (PSO hints)
    // ------------------------------------------------------------------
    {
        let (m, n, k) = (1usize, 6656usize, 6656usize);
        let (x, w, sc) = make_nvfp4_data(m, n, k);
        let bx = upload_slice(&rt, &x);
        let bw = upload_slice(&rt, &w);
        let bs = upload_slice(&rt, &sc);
        let by = rt.alloc_buffer(m * n * 2).expect("by");
        let params = LaminarNvfp4Gemm4rParams {
            n: n as u32,
            k: k as u32,
            gs2,
            add_inplace: 0,
        };

        let p_bare = rt
            .library_pipeline(&lib, "laminar_nvfp4_gemm_4r_h4_bf16_t1")
            .expect("bare");
        let p_hint = rt
            .library_pipeline_with_options(
                &lib,
                "laminar_nvfp4_gemm_4r_h4_bf16_t1",
                &MetalPipelineOptions {
                    tg_size_multiple_of_simd: true,
                    max_total_threads_per_tg: 128,
                    immutable_buffer_mask: LINEAR_IMM,
                    function_constants: &[],
                },
            )
            .expect("hint");
        let p_fc = rt
            .library_pipeline_with_options(
                &lib,
                "laminar_nvfp4_gemm_4r_h4_fc_bf16_t1",
                &MetalPipelineOptions {
                    tg_size_multiple_of_simd: true,
                    max_total_threads_per_tg: 128,
                    immutable_buffer_mask: LINEAR_IMM,
                    function_constants: &[
                        MetalFnConstant::U32(0, k as u32),
                        MetalFnConstant::Bool(1, false),
                    ],
                },
            )
            .expect("fc");

        // Verify parity of FC kernel vs FP64 oracle (first 16 rows)
        rt.dispatch_device_buffers(
            &p_fc,
            &[&bx, &bw, &bs, &by],
            as_bytes(&params),
            [(n as u32).div_ceil(16), 1, 1],
            [128, 1, 1],
            1,
        )
        .expect("fc parity");
        let got = read_bf16_as_f64(&by, 16);
        for row in 0..16 {
            let exp = ref_nvfp4_row(
                &x[..k],
                &w[row * (k / 2)..(row + 1) * (k / 2)],
                &sc[row * (k / 16)..(row + 1) * (k / 16)],
                f64::from(gs2),
            );
            assert!(
                (got[row] - exp).abs() < 0.05 + 0.02 * exp.abs(),
                "FC parity mismatch row {row}: got={} exp={exp}",
                got[row]
            );
        }

        let us_bare = bench_us(
            &rt,
            &p_bare,
            &[&bx, &bw, &bs, &by],
            as_bytes(&params),
            [(n as u32).div_ceil(16), 1, 1],
            [128, 1, 1],
            10,
            60,
        );
        let us_hint = bench_us(
            &rt,
            &p_hint,
            &[&bx, &bw, &bs, &by],
            as_bytes(&params),
            [(n as u32).div_ceil(16), 1, 1],
            [128, 1, 1],
            10,
            60,
        );
        let us_fc = bench_us(
            &rt,
            &p_fc,
            &[&bx, &bw, &bs, &by],
            as_bytes(&params),
            [(n as u32).div_ceil(16), 1, 1],
            [128, 1, 1],
            10,
            60,
        );
        let weight_bytes = (n * (k / 2 + k / 16)) as f64;
        eprintln!(
            "[Win #1 & #5] NVFP4 4r_h4_t1 (M=1, N={n}, K={k}): bare={us_bare:.1}us ({:.1} GB/s) | hinted={us_hint:.1}us ({:.1} GB/s) | FC(K,add)={us_fc:.1}us ({:.1} GB/s)",
            weight_bytes / (us_bare * 1e3),
            weight_bytes / (us_hint * 1e3),
            weight_bytes / (us_fc * 1e3),
        );
    }

    // ------------------------------------------------------------------
    // 2. Parity + Benchmark: Win #6 (Split-K for skinny decode N=512)
    // ------------------------------------------------------------------
    for &(n, k) in &[(512usize, 6656usize), (512usize, 16384usize)] {
        let (x, w, sc) = make_nvfp4_data(1, n, k);
        let bx = upload_slice(&rt, &x);
        let bw = upload_slice(&rt, &w);
        let bs = upload_slice(&rt, &sc);
        let by = rt.alloc_buffer(n * 2).expect("by");

        let p_gemv = rt
            .library_pipeline_with_options(
                &lib,
                "laminar_gemv_nvfp4_bf16",
                &MetalPipelineOptions {
                    tg_size_multiple_of_simd: true,
                    max_total_threads_per_tg: 128,
                    immutable_buffer_mask: LINEAR_IMM,
                    function_constants: &[],
                },
            )
            .expect("gemv");
        let p_4r = rt
            .library_pipeline_with_options(
                &lib,
                "laminar_nvfp4_gemm_4r_h4_bf16_t1",
                &MetalPipelineOptions {
                    tg_size_multiple_of_simd: true,
                    max_total_threads_per_tg: 128,
                    immutable_buffer_mask: LINEAR_IMM,
                    function_constants: &[],
                },
            )
            .expect("4r");
        let p_sk = rt
            .library_pipeline_with_options(
                &lib,
                "laminar_nvfp4_gemm_splitk_f32_t1",
                &MetalPipelineOptions {
                    tg_size_multiple_of_simd: true,
                    max_total_threads_per_tg: 128,
                    immutable_buffer_mask: LINEAR_IMM,
                    function_constants: &[],
                },
            )
            .expect("splitk");
        let p_red = rt
            .library_pipeline_with_options(
                &lib,
                "laminar_splitk_reduce_f32_to_bf16",
                &MetalPipelineOptions {
                    tg_size_multiple_of_simd: true,
                    max_total_threads_per_tg: 256,
                    immutable_buffer_mask: 0b101,
                    function_constants: &[],
                },
            )
            .expect("reduce");

        let gp = GemvLegacyParams {
            gs2,
            n: n as u32,
            k: k as u32,
        };
        let us_gemv = bench_us(
            &rt,
            &p_gemv,
            &[&bx, &bw, &bs, &by],
            as_bytes(&gp),
            [(n as u32).div_ceil(8), 1, 1],
            [128, 1, 1],
            10,
            80,
        );
        let p4 = LaminarNvfp4Gemm4rParams {
            n: n as u32,
            k: k as u32,
            gs2,
            add_inplace: 0,
        };
        let us_4r = bench_us(
            &rt,
            &p_4r,
            &[&bx, &bw, &bs, &by],
            as_bytes(&p4),
            [(n as u32).div_ceil(16), 1, 1],
            [128, 1, 1],
            10,
            80,
        );

        let mut sk_summary = String::new();
        for split_k in [2u32, 4, 8] {
            let bpart = rt.alloc_buffer((split_k as usize) * n * 4).expect("bpart");
            let skp = SplitKParams {
                n: n as u32,
                k: k as u32,
                split_k,
                gs2,
            };
            let rp = SplitKReduceParams {
                n: n as u32,
                split_k,
            };
            // Verify FP64 parity
            rt.dispatch_device_buffers(
                &p_sk,
                &[&bx, &bw, &bs, &bpart],
                as_bytes(&skp),
                [(n as u32).div_ceil(8), 1, split_k],
                [128, 1, 1],
                1,
            )
            .expect("sk parity");
            rt.dispatch_device_buffers(
                &p_red,
                &[&bpart, &by],
                as_bytes(&rp),
                [(n as u32).div_ceil(256), 1, 1],
                [256, 1, 1],
                1,
            )
            .expect("red parity");
            let got = read_bf16_as_f64(&by, 16);
            for row in 0..16 {
                let exp = ref_nvfp4_row(
                    &x[..k],
                    &w[row * (k / 2)..(row + 1) * (k / 2)],
                    &sc[row * (k / 16)..(row + 1) * (k / 16)],
                    f64::from(gs2),
                );
                assert!(
                    (got[row] - exp).abs() < 0.05 + 0.02 * exp.abs(),
                    "SplitK={split_k} parity mismatch row {row}: got={} exp={exp}",
                    got[row]
                );
            }
            let us_k = bench_us(
                &rt,
                &p_sk,
                &[&bx, &bw, &bs, &bpart],
                as_bytes(&skp),
                [(n as u32).div_ceil(8), 1, split_k],
                [128, 1, 1],
                10,
                80,
            );
            let us_r = bench_us(
                &rt,
                &p_red,
                &[&bpart, &by],
                as_bytes(&rp),
                [(n as u32).div_ceil(256), 1, 1],
                [256, 1, 1],
                10,
                80,
            );
            let _ = write!(
                sk_summary,
                " | splitK={split_k}: {:.1}us ({:.1}+{:.1})",
                us_k + us_r,
                us_k,
                us_r
            );
        }
        eprintln!(
            "[Win #6 Split-K] Skinny (M=1, N={n}, K={k}): gemv(8r)={us_gemv:.1}us | 4r_h4={us_4r:.1}us{sk_summary}"
        );
    }

    // ------------------------------------------------------------------
    // 3. Win #8: Live M5 Max Autotuner Sweep across M = 1, 4, 8, 16, 24, 32, 64, 128, 256
    //    (including brand-new `laminar_nvfp4_gemm_m4_16x32x64`!)
    // ------------------------------------------------------------------
    {
        let (n, k) = (6656usize, 6656usize);
        let max_m = 256usize;
        let (x, w, sc) = make_nvfp4_data(max_m, n, k);
        let bx = upload_slice(&rt, &x);
        let bw = upload_slice(&rt, &w);
        let bs = upload_slice(&rt, &sc);
        let by = rt.alloc_buffer(max_m * n * 2).expect("by");

        let opts128 = MetalPipelineOptions {
            tg_size_multiple_of_simd: true,
            max_total_threads_per_tg: 128,
            immutable_buffer_mask: LINEAR_IMM,
            function_constants: &[],
        };
        let p_gemv = rt
            .library_pipeline_with_options(&lib, "laminar_gemv_nvfp4_bf16", &opts128)
            .expect("gemv");
        let p_gemm16 = rt
            .library_pipeline(&lib, "laminar_gemm_nvfp4_bf16")
            .expect("gemm16");
        let p_4r_t4 = rt
            .library_pipeline_with_options(&lib, "laminar_nvfp4_gemm_4r_h4_bf16_t4", &opts128)
            .expect("4r_t4");
        let p_4r_t8 = rt
            .library_pipeline_with_options(&lib, "laminar_nvfp4_gemm_4r_h4_bf16_t8", &opts128)
            .expect("4r_t8");
        let p_m4_16 = rt
            .library_pipeline_with_options(&lib, "laminar_nvfp4_gemm_m4_16x32x64", &opts128)
            .expect("m4_16");
        let p_m4_64 = rt
            .library_pipeline_with_options(&lib, "laminar_nvfp4_gemm_m4_64x32x64", &opts128)
            .expect("m4_64");
        let p_m4_128 = rt
            .library_pipeline_with_options(&lib, "laminar_nvfp4_gemm_m4_128x64x64", &opts128)
            .expect("m4_128");
        let p_m4_fc = rt
            .library_pipeline_with_options(
                &lib,
                "laminar_nvfp4_gemm_m4_fc_64x32x64",
                &MetalPipelineOptions {
                    tg_size_multiple_of_simd: true,
                    max_total_threads_per_tg: 128,
                    immutable_buffer_mask: LINEAR_IMM,
                    function_constants: &[
                        MetalFnConstant::U32(0, k as u32),
                        MetalFnConstant::Bool(1, false),
                    ],
                },
            )
            .expect("m4_fc");

        // Verify parity of new m4_16x32x64 at M=16
        let mp16 = LaminarNvfp4GemmM4Params {
            m: 16,
            n: n as u32,
            k: k as u32,
            gs2,
            add_inplace: 0,
        };
        rt.dispatch_device_buffers(
            &p_m4_16,
            &[&bx, &bw, &bs, &by],
            as_bytes(&mp16),
            [(n as u32).div_ceil(32), 1, 1],
            [128, 1, 1],
            1,
        )
        .expect("m4_16 parity");
        let got16 = read_bf16_as_f64(&by, 16 * n);
        for row in [0usize, 7, 15] {
            for col in [0usize, 13, 31] {
                let exp = ref_nvfp4_row(
                    &x[row * k..(row + 1) * k],
                    &w[col * (k / 2)..(col + 1) * (k / 2)],
                    &sc[col * (k / 16)..(col + 1) * (k / 16)],
                    f64::from(gs2),
                );
                let g = got16[row * n + col];
                assert!(
                    (g - exp).abs() < 0.08 + 0.02 * exp.abs(),
                    "m4_16x32x64 mismatch ({row},{col}): got={g} exp={exp}"
                );
            }
        }

        eprintln!("\n=== [Win #8] Live M5 Max Autotuner Sweep (NVFP4 N={n}, K={k}) ===");
        for &m in &[1usize, 4, 8, 16, 24, 32, 64, 128, 256] {
            let mut results: Vec<(&str, f64)> = Vec::new();
            let mp = LaminarNvfp4GemmM4Params {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                gs2,
                add_inplace: 0,
            };
            let lp = GemmLegacyParams {
                gs2,
                m: m as u32,
                n: n as u32,
                k: k as u32,
            };
            if m == 1 {
                let gp = GemvLegacyParams {
                    gs2,
                    n: n as u32,
                    k: k as u32,
                };
                results.push((
                    "gemv_8r",
                    bench_us(
                        &rt,
                        &p_gemv,
                        &[&bx, &bw, &bs, &by],
                        as_bytes(&gp),
                        [(n as u32).div_ceil(8), 1, 1],
                        [128, 1, 1],
                        8,
                        40,
                    ),
                ));
            }
            if m == 4 {
                let p4 = LaminarNvfp4Gemm4rParams {
                    n: n as u32,
                    k: k as u32,
                    gs2,
                    add_inplace: 0,
                };
                results.push((
                    "4r_h4_t4",
                    bench_us(
                        &rt,
                        &p_4r_t4,
                        &[&bx, &bw, &bs, &by],
                        as_bytes(&p4),
                        [(n as u32).div_ceil(16), 1, 1],
                        [128, 1, 1],
                        8,
                        40,
                    ),
                ));
            }
            if m == 8 || m == 16 {
                let p4 = LaminarNvfp4Gemm4rParams {
                    n: n as u32,
                    k: k as u32,
                    gs2,
                    add_inplace: 0,
                };
                results.push((
                    "4r_h4_t8",
                    bench_us(
                        &rt,
                        &p_4r_t8,
                        &[&bx, &bw, &bs, &by],
                        as_bytes(&p4),
                        [(n as u32).div_ceil(8), (m / 8) as u32, 1],
                        [128, 1, 1],
                        8,
                        40,
                    ),
                ));
            }
            if (4..=32).contains(&m) {
                results.push((
                    "legacy_m4_16x16",
                    bench_us(
                        &rt,
                        &p_gemm16,
                        &[&bx, &bw, &bs, &by],
                        as_bytes(&lp),
                        [(n as u32).div_ceil(16), (m as u32).div_ceil(16), 1],
                        [256, 1, 1],
                        8,
                        40,
                    ),
                ));
            }
            if m >= 8 {
                results.push((
                    "m4_16x32x64",
                    bench_us(
                        &rt,
                        &p_m4_16,
                        &[&bx, &bw, &bs, &by],
                        as_bytes(&mp),
                        [(n as u32).div_ceil(32), (m as u32).div_ceil(16), 1],
                        [128, 1, 1],
                        8,
                        40,
                    ),
                ));
                results.push((
                    "m4_64x32x64",
                    bench_us(
                        &rt,
                        &p_m4_64,
                        &[&bx, &bw, &bs, &by],
                        as_bytes(&mp),
                        [(n as u32).div_ceil(32), (m as u32).div_ceil(64), 1],
                        [128, 1, 1],
                        8,
                        40,
                    ),
                ));
                results.push((
                    "m4_fc_64x32x64",
                    bench_us(
                        &rt,
                        &p_m4_fc,
                        &[&bx, &bw, &bs, &by],
                        as_bytes(&mp),
                        [(n as u32).div_ceil(32), (m as u32).div_ceil(64), 1],
                        [128, 1, 1],
                        8,
                        40,
                    ),
                ));
            }
            if m >= 32 {
                results.push((
                    "m4_128x64x64",
                    bench_us(
                        &rt,
                        &p_m4_128,
                        &[&bx, &bw, &bs, &by],
                        as_bytes(&mp),
                        [(n as u32).div_ceil(64), (m as u32).div_ceil(128), 1],
                        [128, 1, 1],
                        8,
                        40,
                    ),
                ));
            }
            results.sort_by(|a, b| a.1.total_cmp(&b.1));
            let best = results[0];
            let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
            let tflops = flops / (best.1 * 1e6);
            let line: Vec<String> = results
                .iter()
                .map(|(name, us)| format!("{name}={us:.1}us"))
                .collect();
            eprintln!(
                "  M={m:>3}: WINNER={:<15} ({:.2} TFLOP/s) | {}",
                best.0,
                tflops,
                line.join(" | ")
            );
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    reason = "Compares BlockIr TileMmaCompute SharedTile round-trip vs TileMmaDirectDst on live M5 Max GPU."
)]
fn test_live_metal4_block_ir_direct_dst_vs_shared_roundtrip() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = KernelCache::new(dir.path().to_path_buf()).expect("KernelCache::new");
    if !MetalRuntime::is_available(&cache) {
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
            KernelAbiParam::Scalar(ScalarParam::new("m_dim", QuantEncoding::U32)),
            KernelAbiParam::Scalar(ScalarParam::new("n_dim", QuantEncoding::U32)),
            KernelAbiParam::Scalar(ScalarParam::new("k_dim", QuantEncoding::U32)),
        ],
    };

    // Kernel A: via c_shared[32*32] + sync_cta() + store loop
    let k_shared = {
        let mut body = vec![
            let_u32("m0", bid_y() * u32_lit(32)),
            let_u32("n0", bid_x() * u32_lit(32)),
            BlockStmt::MmaTile(MmaTileOp {
                label: "mma_shared".to_owned(),
                m: 32,
                n: 32,
                k: 64,
                a_src: MmaSourceKind::DeviceTensor,
                b_src: MmaSourceKind::DeviceTensor,
                a_buf: "a_dev".to_owned(),
                b_buf: "b_dev".to_owned(),
                in_dynamic_loop: false,
                compute: Some(Box::new(TileMmaCompute {
                    c_shared: "s_c".to_owned(),
                    direct_dst: None,
                    a_ty: ScalarType::F16,
                    b_ty: ScalarType::F16,
                    transpose_b: true,
                    lda: var("k_dim"),
                    ldb: var("k_dim"),
                    a_offset: var("m0") * var("k_dim"),
                    b_offset: var("n0") * var("k_dim"),
                    m_valid: u32_lit(32),
                    n_valid: u32_lit(32),
                    zero_init_c: true,
                })),
                fast_body: Vec::new(),
                tail_guard: MmaTailGuard::UniformGuarded {
                    guard_cond: var("m0").lt(var("m_dim")),
                    tail_fallback: vec![BlockStmt::Comment("oob".to_owned())],
                },
            }),
            sync_cta(),
            lane_pred(
                tid_x().lt(u32_lit(128)),
                vec![l_comptime_for(
                    "s",
                    u32_lit(0),
                    u32_lit(8),
                    vec![
                        l_let_u32("idx", tid_x() + var("s") * u32_lit(128)),
                        l_let_u32("r", var("idx") / u32_lit(32)),
                        l_let_u32("c", var("idx") % u32_lit(32)),
                        l_store_global(
                            "c_out",
                            ScalarType::F32,
                            (var("m0") + var("r")) * var("n_dim") + (var("n0") + var("c")),
                            load_shared("s_c", ScalarType::F32, var("idx"), AccessScope::CrossWarp),
                        ),
                    ],
                )],
            ),
        ];
        let mut k = mk_kernel(
            "laminar_block_mma_shared_rt",
            abi.clone(),
            LaunchGeometry {
                block_dim: [128, 1, 1],
                default_grid: [1, 1, 1],
                cluster_size: 1,
                min_blocks_per_sm: 1,
            },
            vec![SharedAlloc::new("s_c", ScalarType::F32, 32 * 32, 0)],
            std::mem::take(&mut body),
        );
        k = specialize_block_kernel(&k, &BTreeMap::new()).expect("spec shared");
        run_block_passes(&mut k).expect("passes shared");
        k
    };

    // Kernel B: TileMmaDirectDst (ZERO shared memory, ZERO CTA barrier, direct c_coop -> device!)
    let k_direct = {
        let mut k = mk_kernel(
            "laminar_block_mma_direct_dst",
            abi,
            LaunchGeometry {
                block_dim: [128, 1, 1],
                default_grid: [1, 1, 1],
                cluster_size: 1,
                min_blocks_per_sm: 1,
            },
            vec![],
            vec![
                let_u32("m0", bid_y() * u32_lit(32)),
                let_u32("n0", bid_x() * u32_lit(32)),
                BlockStmt::MmaTile(MmaTileOp {
                    label: "mma_direct".to_owned(),
                    m: 32,
                    n: 32,
                    k: 64,
                    a_src: MmaSourceKind::DeviceTensor,
                    b_src: MmaSourceKind::DeviceTensor,
                    a_buf: "a_dev".to_owned(),
                    b_buf: "b_dev".to_owned(),
                    in_dynamic_loop: false,
                    compute: Some(Box::new(TileMmaCompute {
                        c_shared: String::new(),
                        direct_dst: Some(TileMmaDirectDst {
                            dst_buf: "c_out".to_owned(),
                            dst_ty: ScalarType::F32,
                            ldc: var("n_dim"),
                            c_offset: var("m0") * var("n_dim") + var("n0"),
                            add_inplace: false,
                        }),
                        a_ty: ScalarType::F16,
                        b_ty: ScalarType::F16,
                        transpose_b: true,
                        lda: var("k_dim"),
                        ldb: var("k_dim"),
                        a_offset: var("m0") * var("k_dim"),
                        b_offset: var("n0") * var("k_dim"),
                        m_valid: u32_lit(32),
                        n_valid: u32_lit(32),
                        zero_init_c: true,
                    })),
                    fast_body: Vec::new(),
                    tail_guard: MmaTailGuard::UniformGuarded {
                        guard_cond: var("m0").lt(var("m_dim")),
                        tail_fallback: vec![BlockStmt::Comment("oob".to_owned())],
                    },
                }),
            ],
        );
        run_block_passes(&mut k).expect("passes direct");
        k
    };

    // 1. Verify exact parity on 32x32x64 against eval_block_ir(F64)
    {
        let (m, n, k) = (32usize, 32usize, 64usize);
        let mut a_bytes = vec![0u8; m * k * 2];
        let mut b_bytes = vec![0u8; n * k * 2];
        for i in 0..m * k {
            let h = f64_to_f16((((i * 7 + 3) % 13) as f64 - 6.0) * 0.25);
            a_bytes[i * 2..i * 2 + 2].copy_from_slice(&h.to_le_bytes());
        }
        for i in 0..n * k {
            let h = f64_to_f16((((i * 5 + 1) % 11) as f64 - 5.0) * 0.25);
            b_bytes[i * 2..i * 2 + 2].copy_from_slice(&h.to_le_bytes());
        }
        let mut ref_out = vec![0u8; m * n * 4];
        eval_block_ir(
            &k_direct,
            &mut [&mut a_bytes.clone(), &mut b_bytes.clone(), &mut ref_out],
            &[
                EvalScalar::U32(m as u32),
                EvalScalar::U32(n as u32),
                EvalScalar::U32(k as u32),
            ],
            [1, 1, 1],
            [128, 1, 1],
            EvalPrecision::F64,
        )
        .expect("eval_block_ir direct");

        let mut msl = String::from(METAL_PRELUDE);
        emit_block_kernel_metal(&mut msl, &k_shared);
        emit_block_kernel_metal(&mut msl, &k_direct);
        let lib = rt
            .compile_library_with_version(&msl, MetalLanguageVersion::Auto)
            .expect("compile mma bench");

        let ba = upload_slice(&rt, &a_bytes);
        let bb = upload_slice(&rt, &b_bytes);
        let bc = rt.alloc_buffer(m * n * 4).expect("bc");
        let p = BlockMmaBenchParams {
            m_dim: m as u32,
            n_dim: n as u32,
            k_dim: k as u32,
        };
        let p_dir = rt
            .library_pipeline(&lib, "laminar_block_mma_direct_dst")
            .expect("p_dir");
        rt.dispatch_device_buffers(
            &p_dir,
            &[&ba, &bb, &bc],
            as_bytes(&p),
            [1, 1, 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch direct parity");
        let got_bytes = bc.as_bytes();
        for i in 0..m * n {
            let g = f32::from_le_bytes(got_bytes[i * 4..i * 4 + 4].try_into().unwrap());
            let r = f32::from_le_bytes(ref_out[i * 4..i * 4 + 4].try_into().unwrap());
            assert!(
                (g - r).abs() < 1e-3,
                "direct_dst mismatch idx={i}: got={g} ref={r}"
            );
        }

        // 2. Benchmark 1024x1024x64 grid: SharedTile round-trip vs TileMmaDirectDst
        let (bm, bn, bk) = (1024usize, 1024usize, 64usize);
        let ba_big = rt.alloc_buffer(bm * bk * 2).expect("ba_big");
        let bb_big = rt.alloc_buffer(bn * bk * 2).expect("bb_big");
        let bc_big = rt.alloc_buffer(bm * bn * 4).expect("bc_big");
        let p_big = BlockMmaBenchParams {
            m_dim: bm as u32,
            n_dim: bn as u32,
            k_dim: bk as u32,
        };
        let p_sh = rt
            .library_pipeline(&lib, "laminar_block_mma_shared_rt")
            .expect("p_sh");
        let us_sh = bench_us(
            &rt,
            &p_sh,
            &[&ba_big, &bb_big, &bc_big],
            as_bytes(&p_big),
            [32, 32, 1],
            [128, 1, 1],
            10,
            100,
        );
        let us_dir = bench_us(
            &rt,
            &p_dir,
            &[&ba_big, &bb_big, &bc_big],
            as_bytes(&p_big),
            [32, 32, 1],
            [128, 1, 1],
            10,
            100,
        );
        eprintln!(
            "[Win #7 BlockIr TileMmaDirectDst] 1024x1024x64 Metal 4 matmul2d: SharedTile+barrier={us_sh:.1}us | DeviceDirect={us_dir:.1}us ({:+.1}%)",
            ((us_sh - us_dir) / us_sh) * 100.0
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::similar_names,
    reason = "Live Apple Silicon Metal parity test for zero-SMEM lm_head_m1 and fused add_inplace NVFP4 kernels."
)]
fn metal_nvfp4_lm_head_m1_and_add_inplace_parity() {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LmHeadParams {
        gs2: f32,
        out_mul: f32,
        softcap: f32,
        m: u32,
        vocab: u32,
        k: u32,
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let cache = KernelCache::new(dir.path().to_path_buf()).expect("KernelCache::new");
    if !MetalRuntime::is_available(&cache) {
        return;
    }
    let rt = MetalRuntime::new(&cache).expect("MetalRuntime::new");
    let is_m4 = rt.supports_metal4_mpp();

    let mut spec = CanonicalBundleSpec::default();
    spec.weight_precisions
        .push(laminar_core::dsl::CanonicalWeightPrecision::Nvfp4W4A16);
    let msl = emit_canonical_decoder_metal_source(&spec).expect("emit canonical metal");
    let lib = rt
        .compile_library_with_version(&msl, MetalLanguageVersion::Auto)
        .expect("compile canonical metal");

    let opts128 = MetalPipelineOptions {
        tg_size_multiple_of_simd: true,
        max_total_threads_per_tg: 128,
        immutable_buffer_mask: LINEAR_IMM,
        function_constants: &[],
    };
    let opts_small = MetalPipelineOptions {
        tg_size_multiple_of_simd: true,
        max_total_threads_per_tg: if is_m4 { 256 } else { 64 },
        immutable_buffer_mask: LINEAR_IMM,
        function_constants: &[],
    };

    let p_lm_m1 = rt
        .library_pipeline_with_options(&lib, "laminar_lm_head_nvfp4_f32_m1", &opts128)
        .expect("lm_head_m1");
    let p_lm_all = rt
        .library_pipeline(&lib, "laminar_lm_head_nvfp4_f32")
        .expect("lm_head");
    let p_gemv_add = rt
        .library_pipeline_with_options(&lib, "laminar_gemv_nvfp4_bf16_add", &opts128)
        .expect("gemv_add");
    let p_gemm_add = rt
        .library_pipeline_with_options(&lib, "laminar_gemm_nvfp4_bf16_add", &opts_small)
        .expect("gemm_add");

    // 1. Verify `laminar_lm_head_nvfp4_f32_m1` with out_mul + softcap=20.0
    let (vocab, k, gs2, out_mul, softcap) = (131usize, 512usize, 0.25f32, 0.75f32, 20.0f32);
    let (x, w, sc) = make_nvfp4_data(1, vocab, k);
    let bx = upload_slice(&rt, &x);
    let bw = upload_slice(&rt, &w);
    let bs = upload_slice(&rt, &sc);
    let blog_m1 = rt.alloc_buffer(vocab * 4).expect("blog_m1");
    let blog_all = rt.alloc_buffer(vocab * 4).expect("blog_all");
    let lp = LmHeadParams {
        gs2,
        out_mul,
        softcap,
        m: 1,
        vocab: vocab as u32,
        k: k as u32,
    };
    let gx_lm = (vocab as u32).div_ceil(8);
    rt.dispatch_device_buffers(
        &p_lm_m1,
        &[&bx, &bw, &bs, &blog_m1],
        as_bytes(&lp),
        [gx_lm, 1, 1],
        [128, 1, 1],
        1,
    )
    .expect("lm_head_m1 dispatch");
    rt.dispatch_device_buffers(
        &p_lm_all,
        &[&bx, &bw, &bs, &blog_all],
        as_bytes(&lp),
        [gx_lm, 1, 1],
        [128, 1, 1],
        1,
    )
    .expect("lm_head_all dispatch");
    let bm1 = blog_m1.as_bytes();
    let ball = blog_all.as_bytes();
    for col in 0..vocab {
        let g1 = f32::from_le_bytes(bm1[col * 4..col * 4 + 4].try_into().unwrap());
        let g2 = f32::from_le_bytes(ball[col * 4..col * 4 + 4].try_into().unwrap());
        assert_eq!(
            g1.to_bits(),
            g2.to_bits(),
            "lm_head_m1 must match unified lm_head bit-for-bit at col={col}"
        );
        let raw = ref_nvfp4_row(
            &x,
            &w[col * (k / 2)..(col + 1) * (k / 2)],
            &sc[col * (k / 16)..(col + 1) * (k / 16)],
            f64::from(gs2) * f64::from(out_mul),
        );
        let exp = f64::from(softcap) * (raw / f64::from(softcap)).tanh();
        assert!(
            (f64::from(g1) - exp).abs() < 0.05 + 0.02 * exp.abs(),
            "lm_head_m1 fp64 mismatch col={col}: got={g1} exp={exp}"
        );
    }

    // 2. Verify `laminar_gemv_nvfp4_bf16_add` (M=1) and `laminar_gemm_nvfp4_bf16_add` (M=16)
    let (m_big, n, k2) = (16usize, 99usize, 512usize);
    let (x2, w2, sc2) = make_nvfp4_data(m_big, n, k2);
    let y_init: Vec<u16> = (0..m_big * n)
        .map(|i| (((i % 19) as f32 - 9.0) * 0.125).to_bits() >> 16)
        .map(|b| b as u16)
        .collect();
    let bx2 = upload_slice(&rt, &x2);
    let bw2 = upload_slice(&rt, &w2);
    let bs2 = upload_slice(&rt, &sc2);
    let by1 = upload_slice(&rt, &y_init[..n]);
    let gp = GemvLegacyParams {
        gs2,
        n: n as u32,
        k: k2 as u32,
    };
    rt.dispatch_device_buffers(
        &p_gemv_add,
        &[&bx2, &bw2, &bs2, &by1],
        as_bytes(&gp),
        [(n as u32).div_ceil(8), 1, 1],
        [128, 1, 1],
        1,
    )
    .expect("gemv_add dispatch");
    let got_m1 = read_bf16_as_f64(&by1, n);
    for col in 0..n {
        let dot = ref_nvfp4_row(
            &x2[..k2],
            &w2[col * (k2 / 2)..(col + 1) * (k2 / 2)],
            &sc2[col * (k2 / 16)..(col + 1) * (k2 / 16)],
            f64::from(gs2),
        );
        let init_f = f64::from(f32::from_bits(u32::from(y_init[col]) << 16));
        let exp = init_f + dot;
        assert!(
            (got_m1[col] - exp).abs() < 0.08 + 0.02 * exp.abs(),
            "gemv_add mismatch col={col}: got={} exp={exp}",
            got_m1[col]
        );
    }

    let by16 = upload_slice(&rt, &y_init);
    let mp = GemmLegacyParams {
        gs2,
        m: m_big as u32,
        n: n as u32,
        k: k2 as u32,
    };
    let tg_x = if is_m4 { 256 } else { 64 };
    rt.dispatch_device_buffers(
        &p_gemm_add,
        &[&bx2, &bw2, &bs2, &by16],
        as_bytes(&mp),
        [(n as u32).div_ceil(16), (m_big as u32).div_ceil(16), 1],
        [tg_x, 1, 1],
        1,
    )
    .expect("gemm_add dispatch");
    let got_m16 = read_bf16_as_f64(&by16, m_big * n);
    for row in [0usize, 5, 15] {
        for col in [0usize, 17, 98] {
            let dot = ref_nvfp4_row(
                &x2[row * k2..(row + 1) * k2],
                &w2[col * (k2 / 2)..(col + 1) * (k2 / 2)],
                &sc2[col * (k2 / 16)..(col + 1) * (k2 / 16)],
                f64::from(gs2),
            );
            let init_f = f64::from(f32::from_bits(u32::from(y_init[row * n + col]) << 16));
            let exp = init_f + dot;
            assert!(
                (got_m16[row * n + col] - exp).abs() < 0.08 + 0.02 * exp.abs(),
                "gemm_add mismatch ({row},{col}): got={} exp={exp}",
                got_m16[row * n + col]
            );
        }
    }
}
